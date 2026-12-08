from pathlib import Path
import numpy as np
import pandas as pd


MEAL_TYPES = ["breakfast", "lunch", "dinner"]


def _mealCountsByType(nMeals):
    """Split the catalogue as evenly as possible across the three meal slots."""
    baseCount = nMeals // len(MEAL_TYPES)
    remainder = nMeals % len(MEAL_TYPES)
    return {
        mealType: baseCount + (1 if typeIndex < remainder else 0)
        for typeIndex, mealType in enumerate(MEAL_TYPES)
    }


def generateMealCatalogue(catalogueConfig, seed=None):
    """Generate a reproducible synthetic catalogue for controlled MORL experiments.

    The catalogue is intentionally synthetic. Its purpose is to create known,
    repeatable trade-offs between cost, nutrition, and waste-related signals.
    """
    seed = catalogueConfig.get("seed", 42) if seed is None else seed
    randomGenerator = np.random.default_rng(seed)
    nMeals = int(catalogueConfig.get("nMeals", 99))
    categories = list(catalogueConfig.get("categories", ["quick", "budget", "fresh"]))
    countsByType = _mealCountsByType(nMeals)

    rows = []
    mealId = 0
    for mealType in MEAL_TYPES:
        for _ in range(countsByType[mealType]):
            if mealType == "breakfast":
                cost = randomGenerator.uniform(1.5, 6.0)
                nutritionScore = randomGenerator.normal(0.68, 0.16)
            elif mealType == "lunch":
                cost = randomGenerator.uniform(3.0, 10.0)
                nutritionScore = randomGenerator.normal(0.82, 0.18)
            else:
                cost = randomGenerator.uniform(4.0, 13.0)
                nutritionScore = randomGenerator.normal(0.95, 0.20)

            category = categories[mealId % len(categories)]

            # Synthetic pantry, expiry, and waste signals create controllable trade-offs;
            # they are not intended to represent real dietary measurements.
            pantryUse = randomGenerator.beta(2.0, 2.0)
            expiryUse = randomGenerator.beta(2.4, 2.0)
            wasteRisk = randomGenerator.beta(2.0, 5.0)

            rows.append(
                {
                    "mealId": mealId,
                    "mealType": mealType,
                    "cost": round(float(cost), 3),
                    "nutritionScore": round(float(np.clip(nutritionScore, 0.2, 1.3)), 3),
                    "pantryUse": round(float(pantryUse), 3),
                    "expiryUse": round(float(expiryUse), 3),
                    "wasteRisk": round(float(wasteRisk), 3),
                    "category": category,
                }
            )
            mealId += 1

    catalogueFrame = pd.DataFrame(rows)
    return catalogueFrame.sort_values("mealId").reset_index(drop=True)


def saveMealCatalogue(catalogueFrame, outputPath):
    outputPath = Path(outputPath)
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    catalogueFrame.to_csv(outputPath, index=False)


def loadMealCatalogue(inputPath):
    return pd.read_csv(inputPath)


def getCatalogueStats(catalogueFrame):
    """Return a compact summary of the generated catalogue."""
    return {
        "nMeals": int(len(catalogueFrame)),
        "nBreakfast": int((catalogueFrame["mealType"] == "breakfast").sum()),
        "nLunch": int((catalogueFrame["mealType"] == "lunch").sum()),
        "nDinner": int((catalogueFrame["mealType"] == "dinner").sum()),
        "avgCost": float(catalogueFrame["cost"].mean()),
        "avgNutrition": float(catalogueFrame["nutritionScore"].mean()),
        "avgWasteRisk": float(catalogueFrame["wasteRisk"].mean()),
    }


def checkCatalogueIsValid(catalogueFrame):
    requiredColumns = {
        "mealId",
        "mealType",
        "cost",
        "nutritionScore",
        "pantryUse",
        "expiryUse",
        "wasteRisk",
        "category",
    }
    missingColumns = requiredColumns.difference(catalogueFrame.columns)
    if missingColumns:
        raise ValueError(f"Catalogue missing columns: {sorted(missingColumns)}")

    if len(catalogueFrame) == 0:
        raise ValueError("Catalogue must contain at least one meal.")

    mealTypes = set(catalogueFrame["mealType"].unique())
    if not set(MEAL_TYPES).issubset(mealTypes):
        raise ValueError("Catalogue must contain breakfast, lunch, and dinner meals.")

    expectedIds = list(range(len(catalogueFrame)))
    actualIds = list(catalogueFrame["mealId"].astype(int))
    if actualIds != expectedIds:
        raise ValueError("mealId values must be contiguous and start at zero.")
