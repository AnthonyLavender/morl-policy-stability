import numpy as np
import pytest

from src.envs.mealCatalogue import generateMealCatalogue
from src.envs.mealPlanningEnv import MealPlanningEnv, makeFixedWeightSchedule
from src.utils.config import getEpisodeStepCount


def _makeConfig():
    return {
        "episodeDays": 7,
        "mealsPerDay": 3,
        "weeklyBudget": 105.0,
        "weeklyNutritionTarget": 16.0,
        "maxCostByType": {"breakfast": 6.0, "lunch": 10.0, "dinner": 13.0},
    }


def testEnvironmentRunsForTwentyOneSteps():
    catalogueFrame = generateMealCatalogue({"nMeals": 99, "seed": 1})
    schedule = makeFixedWeightSchedule([0.34, 0.33, 0.33], nSteps=21)
    env = MealPlanningEnv(_makeConfig(), catalogueFrame, schedule, seed=123)

    state = env.reset()
    assert state.shape == (12,)

    done = False
    steps = 0
    while not done:
        validMask = env.getValidActionMask()
        assert validMask.sum() == 33
        action = int(np.flatnonzero(validMask)[0])
        nextState, reward, done, info = env.step(action)
        assert info["isValidAction"] is True
        assert info["slot"] == info["mealType"]
        assert 0.0 <= reward <= 1.0
        assert nextState.shape == (12,)
        steps += 1

    assert steps == 21


def testInvalidSlotActionRaisesError():
    catalogueFrame = generateMealCatalogue({"nMeals": 99, "seed": 1})
    schedule = makeFixedWeightSchedule([0.34, 0.33, 0.33], nSteps=21)
    env = MealPlanningEnv(_makeConfig(), catalogueFrame, schedule, seed=123)
    env.reset()

    lunchAction = int(catalogueFrame[catalogueFrame["mealType"] == "lunch"]["mealId"].iloc[0])
    try:
        env.step(lunchAction)
    except ValueError:
        assert True
    else:
        assert False, "Lunch should not be valid in the breakfast slot."


def testEpisodeStepCountComesFromConfig():
    assert getEpisodeStepCount({"episodeDays": 7, "mealsPerDay": 3}) == 21
    assert getEpisodeStepCount({"environment": {"episodeDays": 5, "mealsPerDay": 2}}) == 10


def testWeightScheduleRequiresExplicitStepCount():
    with pytest.raises(TypeError):
        makeFixedWeightSchedule([0.34, 0.33, 0.33])
