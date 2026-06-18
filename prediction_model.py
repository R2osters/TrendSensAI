"""
Module de prédiction du Dow Jones
Amélioration de la formule de simulation des prix
"""

import numpy as np
import pandas as pd
from scipy import stats

class DowJonesPredictor:
    """
    Classe pour prédire l'évolution du Dow Jones
    avec différentes méthodes de simulation
    """

    def __init__(self, df):
        """
        Initialiser le prédicteur avec les données historiques

        Args:
            df (pd.DataFrame): DataFrame contenant la colonne 'djia' avec les prix historiques
        """
        self.df = df
        self.prix_initial = df["djia"].iloc[-1]

    def calculer_statistiques(self, periode=252):
        """
        Calculer les statistiques nécessaires pour la simulation

        Args:
            periode (int): Nombre de jours pour calculer les statistiques (défaut: 252 jours de trading)

        Returns:
            dict: Dictionnaire contenant moyenne et écart-type des rendements
        """
        # Calculer les rendements logarithmiques
        rendements = np.log(self.df["djia"] / self.df["djia"].shift(1)).dropna()

        # Prendre les N derniers jours pour les statistiques
        rendements_recents = rendements.tail(periode)

        return {
            'moyenne': rendements_recents.mean(),
            'ecart_type': rendements_recents.std(),
            'volatilite_annuelle': rendements_recents.std() * np.sqrt(252)
        }

    def simulation_monte_carlo_basique(self, n_jours=30, n_simulations=1000, graine=None):
        """
        Simulation Monte Carlo basique (votre formule améliorée)

        Args:
            n_jours (int): Nombre de jours à prédire
            n_simulations (int): Nombre de simulations à effectuer
            graine (int): Graine aléatoire pour reproductibilité

        Returns:
            np.array: Prix simulés (n_simulations, n_jours)
        """
        if graine is not None:
            np.random.seed(graine)

        stats_dict = self.calculer_statistiques()
        moyenne = stats_dict['moyenne']
        ecart_type = stats_dict['ecart_type']

        # Générer les rendements aléatoires
        retours_simules = np.random.normal(
            loc=moyenne,
            scale=ecart_type,
            size=(n_simulations, n_jours)
        )

        # Formule améliorée : Prix = Prix_initial * exp(cumsum(rendements))
        prix_simules = self.prix_initial * np.exp(np.cumsum(retours_simules, axis=1))

        return prix_simules

    def simulation_monte_carlo_avancee(self, n_jours=30, n_simulations=1000,
                                       ajustement_drift=True, graine=None):
        """
        Simulation Monte Carlo avancée avec ajustement du drift
        Utilise la formule du mouvement brownien géométrique

        Args:
            n_jours (int): Nombre de jours à prédire
            n_simulations (int): Nombre de simulations
            ajustement_drift (bool): Ajuster le drift pour la variance
            graine (int): Graine aléatoire

        Returns:
            np.array: Prix simulés (n_simulations, n_jours)
        """
        if graine is not None:
            np.random.seed(graine)

        stats_dict = self.calculer_statistiques()
        mu = stats_dict['moyenne']  # Rendement moyen
        sigma = stats_dict['ecart_type']  # Volatilité

        # Ajustement du drift selon le mouvement brownien géométrique
        if ajustement_drift:
            drift = mu - 0.5 * sigma**2
        else:
            drift = mu

        # Générer les incréments de Wiener (mouvement brownien)
        dt = 1  # Pas de temps (1 jour)
        chocs_aleatoires = np.random.normal(0, np.sqrt(dt), size=(n_simulations, n_jours))

        # Formule du mouvement brownien géométrique
        # dS/S = mu*dt + sigma*dW
        # S(t) = S(0) * exp((mu - sigma²/2)*t + sigma*W(t))
        increments = drift * dt + sigma * chocs_aleatoires
        prix_simules = self.prix_initial * np.exp(np.cumsum(increments, axis=1))

        return prix_simules

    def simulation_avec_tendance(self, n_jours=30, n_simulations=1000,
                                 facteur_tendance=0.8, graine=None):
        """
        Simulation avec prise en compte de la tendance récente

        Args:
            n_jours (int): Nombre de jours à prédire
            n_simulations (int): Nombre de simulations
            facteur_tendance (float): Pondération de la tendance récente (0-1)
            graine (int): Graine aléatoire

        Returns:
            np.array: Prix simulés
        """
        if graine is not None:
            np.random.seed(graine)

        # Calculer la tendance récente (30 derniers jours)
        tendance_courte = self.calculer_statistiques(periode=30)
        tendance_longue = self.calculer_statistiques(periode=252)

        # Moyenne pondérée
        mu = (facteur_tendance * tendance_courte['moyenne'] +
              (1 - facteur_tendance) * tendance_longue['moyenne'])

        sigma = tendance_courte['ecart_type']

        # Générer les rendements
        retours_simules = np.random.normal(
            loc=mu,
            scale=sigma,
            size=(n_simulations, n_jours)
        )

        prix_simules = self.prix_initial * np.exp(np.cumsum(retours_simules, axis=1))

        return prix_simules

    def obtenir_statistiques_predictions(self, prix_simules):
        """
        Calculer les statistiques des prédictions

        Args:
            prix_simules (np.array): Tableau des prix simulés

        Returns:
            dict: Statistiques des prédictions
        """
        return {
            'moyenne': np.mean(prix_simules, axis=0),
            'mediane': np.median(prix_simules, axis=0),
            'ecart_type': np.std(prix_simules, axis=0),
            'percentile_5': np.percentile(prix_simules, 5, axis=0),
            'percentile_25': np.percentile(prix_simules, 25, axis=0),
            'percentile_75': np.percentile(prix_simules, 75, axis=0),
            'percentile_95': np.percentile(prix_simules, 95, axis=0),
            'min': np.min(prix_simules, axis=0),
            'max': np.max(prix_simules, axis=0)
        }

    def predire(self, n_jours=30, n_simulations=1000, methode='avancee', **kwargs):
        """
        Méthode principale pour prédire les prix

        Args:
            n_jours (int): Nombre de jours à prédire
            n_simulations (int): Nombre de simulations
            methode (str): 'basique', 'avancee', ou 'tendance'
            **kwargs: Arguments supplémentaires pour la méthode choisie

        Returns:
            dict: Contient 'prix_simules' et 'statistiques'
        """
        if methode == 'basique':
            prix_simules = self.simulation_monte_carlo_basique(
                n_jours, n_simulations, **kwargs
            )
        elif methode == 'avancee':
            prix_simules = self.simulation_monte_carlo_avancee(
                n_jours, n_simulations, **kwargs
            )
        elif methode == 'tendance':
            prix_simules = self.simulation_avec_tendance(
                n_jours, n_simulations, **kwargs
            )
        else:
            raise ValueError(f"Méthode inconnue: {methode}")

        statistiques = self.obtenir_statistiques_predictions(prix_simules)

        return {
            'prix_simules': prix_simules,
            'statistiques': statistiques,
            'prix_initial': self.prix_initial,
            'n_jours': n_jours,
            'n_simulations': n_simulations,
            'methode': methode
        }


# ============================================
# EXEMPLE D'UTILISATION
# ============================================

def exemple_utilisation(df):
    """
    Exemple d'utilisation du prédicteur

    Args:
        df (pd.DataFrame): DataFrame avec colonne 'djia'
    """
    # Créer le prédicteur
    predictor = DowJonesPredictor(df)

    # Méthode 1: Simulation basique (votre formule améliorée)
    resultats_basique = predictor.predire(
        n_jours=30,
        n_simulations=1000,
        methode='basique',
        graine=42
    )

    # Méthode 2: Simulation avancée avec mouvement brownien géométrique
    resultats_avancee = predictor.predire(
        n_jours=30,
        n_simulations=1000,
        methode='avancee',
        ajustement_drift=True,
        graine=42
    )

    # Méthode 3: Simulation avec tendance
    resultats_tendance = predictor.predire(
        n_jours=30,
        n_simulations=1000,
        methode='tendance',
        facteur_tendance=0.7,
        graine=42
    )

    # Afficher les résultats
    print(f"Prix initial: ${predictor.prix_initial:.2f}")
    print(f"\nPrédiction moyenne à J+30:")
    print(f"  Méthode basique: ${resultats_basique['statistiques']['moyenne'][-1]:.2f}")
    print(f"  Méthode avancée: ${resultats_avancee['statistiques']['moyenne'][-1]:.2f}")
    print(f"  Méthode tendance: ${resultats_tendance['statistiques']['moyenne'][-1]:.2f}")

    return resultats_basique, resultats_avancee, resultats_tendance


# ============================================
# VERSION SIMPLIFIÉE (compatible avec votre code)
# ============================================

def prediction_amelioree_simple(df, n_jours=30, n_simulations=1000):
    """
    Version simplifiée compatible avec votre code actuel

    Args:
        df (pd.DataFrame): DataFrame avec colonne 'djia'
        n_jours (int): Nombre de jours à prédire
        n_simulations (int): Nombre de simulations

    Returns:
        np.array: Prix simulés
    """
    # Prix initial
    prix_initial = df["djia"].iloc[-1]

    # Calculer les rendements logarithmiques
    rendements = np.log(df["djia"] / df["djia"].shift(1)).dropna()

    # Statistiques des rendements (252 derniers jours)
    mu = rendements.tail(252).mean()
    sigma = rendements.tail(252).std()

    # Ajustement du drift (amélioration importante!)
    drift = mu - 0.5 * sigma**2

    # Générer les rendements simulés
    retours_simules = np.random.normal(
        loc=drift,
        scale=sigma,
        size=(n_simulations, n_jours)
    )

    # Formule améliorée
    prix_simules = prix_initial * np.exp(np.cumsum(retours_simules, axis=1))

    return prix_simules
