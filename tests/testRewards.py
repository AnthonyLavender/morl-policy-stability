import numpy as np

from src.envs.mealCatalogue import generateMealCatalogue
from src.envs.mealPlanningEnv import MealPlanningEnv, makeFixedWeightSchedule


def _makeEnv():
    envConfig = {
        "episodeDays": 7,
        "mealsPerDay": 3,
        "weeklyBudget": 105.0,
        "weeklyNutritionTarget": 16.0,
        "maxCostByType": {"breakfast": 6.0, "lunch": 10.0, "dinner": 13.0},
    }
    catalogueFrame = generateMealCatalogue({"nMeals": 99, "seed": 2})
    schedule = makeFixedWeightSchedule([0.34, 0.33, 0.33], nSteps=21)
    return MealPlanningEnv(envConfig, catalogueFrame, schedule, seed=99), catalogueFrame


def testVectorRewardIsNormalisedAndScalarIsDotProduct():
    env, _ = _makeEnv()
    validAction = int(np.flatnonzero(env.getValidActionMask())[0])
    scalarReward, vectorReward = env.previewReward(validAction)

    assert vectorReward.shape == (3,)
    assert np.all(vectorReward >= 0.0)
    assert np.all(vectorReward <= 1.0)
    assert np.isclose(scalarReward, float(np.dot([0.34, 0.33, 0.33], vectorReward)))
    assert np.isscalar(scalarReward)
    assert len(vectorReward) == 3


def testCheaperMealGetsAtLeastAsMuchCostReward():
    env, catalogueFrame = _makeEnv()
    breakfastFrame = catalogueFrame[catalogueFrame["mealType"] == "breakfast"]
    cheapAction = int(breakfastFrame.sort_values("cost").iloc[0]["mealId"])
    costlyAction = int(breakfastFrame.sort_values("cost").iloc[-1]["mealId"])

    _, cheapVector = env.previewReward(cheapAction)
    _, costlyVector = env.previewReward(costlyAction)

    assert cheapVector[0] >= costlyVector[0]
