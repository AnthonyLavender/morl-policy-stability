import numpy as np

from src.envs.mealCatalogue import MEAL_TYPES, checkCatalogueIsValid


class MealPlanningEnv:
    """Synthetic 7-day meal-planning environment for MORL stability experiments."""

    def __init__(self, envConfig, catalogueFrame, weightSchedule, seed=0):
        checkCatalogueIsValid(catalogueFrame)
        self.catalogueFrame = catalogueFrame.reset_index(drop=True)
        self.weightSchedule = [np.asarray(thisWeight, dtype=np.float32) for thisWeight in weightSchedule]
        self.randomGenerator = np.random.default_rng(seed)

        self.episodeDays = int(envConfig.get("episodeDays", 7))
        self.mealsPerDay = int(envConfig.get("mealsPerDay", 3))
        self.maxSteps = self.episodeDays * self.mealsPerDay
        self.nActions = len(self.catalogueFrame)
        self.weeklyBudget = float(envConfig.get("weeklyBudget", 105.0))
        self.weeklyNutritionTarget = float(envConfig.get("weeklyNutritionTarget", 16.0))
        self.maxCostByType = envConfig.get("maxCostByType", {})

        if len(self.weightSchedule) != self.maxSteps:
            raise ValueError(f"Weight schedule must contain {self.maxSteps} step weights.")

        self.reset()

    def reset(self):
        """Reset the week and resample the two initial pressure signals."""
        self.currentStep = 0
        self.remainingBudget = self.weeklyBudget
        self.nutritionSoFar = 0.0
        self.selectedMealIds = []
        self.selectedCategories = []
        self.pantryPressure = float(self.randomGenerator.uniform(0.45, 0.75))
        self.expiryUrgency = float(self.randomGenerator.uniform(0.45, 0.75))
        return self.getState()

    def getCurrentMealType(self):
        return MEAL_TYPES[self.currentStep % self.mealsPerDay]

    def getCurrentWeights(self):
        return self.weightSchedule[self.currentStep]

    def getValidActionMask(self):
        """Return a boolean mask so agents cannot pick meals for the wrong slot."""
        if self.currentStep >= self.maxSteps:
            return np.zeros(self.nActions, dtype=bool)
        mealType = self.getCurrentMealType()
        return (self.catalogueFrame["mealType"].to_numpy() == mealType)

    def getState(self):
        """Build the 12-value state vector used by the DQN."""
        if self.currentStep >= self.maxSteps:
            weights = self.weightSchedule[-1]
            slotType = MEAL_TYPES[-1]
            dayNorm = 1.0
        else:
            weights = self.getCurrentWeights()
            slotType = self.getCurrentMealType()
            dayIndex = self.currentStep // self.mealsPerDay
            dayNorm = dayIndex / max(1, self.episodeDays - 1)

        nutritionGap = max(0.0, self.weeklyNutritionTarget - self.nutritionSoFar)
        nutritionGapNorm = np.clip(nutritionGap / self.weeklyNutritionTarget, 0.0, 1.0)
        remainingBudgetNorm = np.clip(self.remainingBudget / self.weeklyBudget, 0.0, 1.0)
        repetitionPressure = self._getRepetitionPressure()

        return np.asarray(
            [
                dayNorm,
                1.0 if slotType == "breakfast" else 0.0,
                1.0 if slotType == "lunch" else 0.0,
                1.0 if slotType == "dinner" else 0.0,
                remainingBudgetNorm,
                nutritionGapNorm,
                self.pantryPressure,
                self.expiryUrgency,
                repetitionPressure,
                float(weights[0]),
                float(weights[1]),
                float(weights[2]),
            ],
            dtype=np.float32,
        )

    def previewReward(self, action):
        """Score an action without mutating state; used by the greedy baseline."""
        mealRow = self.catalogueFrame.iloc[int(action)]
        weights = self.getCurrentWeights()
        vectorReward = self._getVectorReward(mealRow)
        scalarReward = float(np.dot(weights, vectorReward))
        return scalarReward, vectorReward

    def step(self, action):
        if self.currentStep >= self.maxSteps:
            raise RuntimeError("Cannot step after episode is done. Call reset().")

        action = int(action)
        validMask = self.getValidActionMask()
        isValidAction = bool(validMask[action]) if 0 <= action < self.nActions else False
        if not isValidAction:
            raise ValueError(f"Invalid action {action} for meal slot {self.getCurrentMealType()}.")

        mealRow = self.catalogueFrame.iloc[action]
        weights = self.getCurrentWeights()
        vectorReward = self._getVectorReward(mealRow)
        scalarReward = float(np.dot(weights, vectorReward))

        # Apply the chosen meal to the weekly state after its reward has been scored.
        self.remainingBudget -= float(mealRow["cost"])
        self.nutritionSoFar += float(mealRow["nutritionScore"])
        self.selectedMealIds.append(int(mealRow["mealId"]))
        self.selectedCategories.append(str(mealRow["category"]))
        self._updateWasteState(mealRow)

        info = {
            "step": self.currentStep,
            "day": self.currentStep // self.mealsPerDay,
            "slot": self.getCurrentMealType(),
            "weights": weights.copy(),
            "selectedAction": action,
            "mealId": int(mealRow["mealId"]),
            "mealType": str(mealRow["mealType"]),
            "category": str(mealRow["category"]),
            "cost": float(mealRow["cost"]),
            "nutritionScore": float(mealRow["nutritionScore"]),
            "pantryUse": float(mealRow["pantryUse"]),
            "expiryUse": float(mealRow["expiryUse"]),
            "wasteRisk": float(mealRow["wasteRisk"]),
            "scalarReward": scalarReward,
            "rCost": float(vectorReward[0]),
            "rNutrition": float(vectorReward[1]),
            "rWaste": float(vectorReward[2]),
            "isValidAction": isValidAction,
            "validActionCount": int(validMask.sum()),
        }

        self.currentStep += 1
        done = self.currentStep >= self.maxSteps
        nextState = self.getState()
        return nextState, scalarReward, done, info

    def _getVectorReward(self, mealRow):
        """Return [cost, nutrition, waste] rewards where higher is always better."""
        mealType = str(mealRow["mealType"])
        maxCost = float(self.maxCostByType.get(mealType, max(1.0, mealRow["cost"])))

        # Cheaper meals score higher; overspending adds a small extra penalty.
        rCost = 1.0 - (float(mealRow["cost"]) / maxCost)
        if float(mealRow["cost"]) > self.remainingBudget:
            rCost -= 0.20
        rCost = np.clip(rCost, 0.0, 1.0)

        # Nutrition is a synthetic adequacy score, normalised to the catalogue range.
        rNutrition = np.clip(float(mealRow["nutritionScore"]) / 1.30, 0.0, 1.0)

        # Waste reward favours pantry/expiry use and low waste risk. Repetition
        # adds a small penalty so repeated choices are not treated as cost-free.
        pantryFit = float(mealRow["pantryUse"]) * self.pantryPressure
        expiryFit = float(mealRow["expiryUse"]) * self.expiryUrgency
        wasteAvoidance = 1.0 - float(mealRow["wasteRisk"])
        repetitionPenalty = self._getActionRepetitionPenalty(mealRow)
        rWaste = 0.35 * pantryFit + 0.35 * expiryFit + 0.30 * wasteAvoidance - repetitionPenalty
        rWaste = np.clip(rWaste, 0.0, 1.0)

        return np.asarray([rCost, rNutrition, rWaste], dtype=np.float32)

    def _updateWasteState(self, mealRow):
        # Pressure rises over time unless the selected meal uses pantry or expiring items.
        self.pantryPressure = float(
            np.clip(0.90 * self.pantryPressure + 0.08 - 0.35 * float(mealRow["pantryUse"]), 0.0, 1.0)
        )
        self.expiryUrgency = float(
            np.clip(0.88 * self.expiryUrgency + 0.10 - 0.35 * float(mealRow["expiryUse"]), 0.0, 1.0)
        )

    def _getActionRepetitionPenalty(self, mealRow):
        mealPenalty = 0.08 if int(mealRow["mealId"]) in self.selectedMealIds else 0.0
        categoryPenalty = 0.04 if str(mealRow["category"]) in self.selectedCategories[-4:] else 0.0
        return mealPenalty + categoryPenalty

    def _getRepetitionPressure(self):
        if not self.selectedMealIds:
            return 0.0
        repeatedMeals = len(self.selectedMealIds) - len(set(self.selectedMealIds))
        recentCategories = self.selectedCategories[-6:]
        repeatedCategories = len(recentCategories) - len(set(recentCategories))
        rawPressure = (repeatedMeals + 0.5 * repeatedCategories) / max(1, len(self.selectedMealIds))
        return float(np.clip(rawPressure, 0.0, 1.0))


def makeFixedWeightSchedule(weights, nSteps):
    return [np.asarray(weights, dtype=np.float32) for _ in range(nSteps)]


def makeAbruptWeightSchedule(startWeights, endWeights, shiftStep, nSteps):
    schedule = []
    for stepIndex in range(nSteps):
        if stepIndex < shiftStep:
            schedule.append(np.asarray(startWeights, dtype=np.float32))
        else:
            schedule.append(np.asarray(endWeights, dtype=np.float32))
    return schedule


def makeGradualWeightSchedule(startWeights, endWeights, startStep, endStep, nSteps):
    """Linearly interpolate weights during a shift window."""
    startWeights = np.asarray(startWeights, dtype=np.float32)
    endWeights = np.asarray(endWeights, dtype=np.float32)
    schedule = []
    for stepIndex in range(nSteps):
        if stepIndex <= startStep:
            alpha = 0.0
        elif stepIndex >= endStep:
            alpha = 1.0
        else:
            alpha = (stepIndex - startStep) / max(1, endStep - startStep)
        schedule.append((1.0 - alpha) * startWeights + alpha * endWeights)
    return schedule


def makeShockWeightSchedule(startWeights, shockWeights, startStep, endStep, nSteps):
    """Optional development schedule: switch temporarily, then return to the start weights."""
    schedule = []
    for stepIndex in range(nSteps):
        if startStep <= stepIndex < endStep:
            schedule.append(np.asarray(shockWeights, dtype=np.float32))
        else:
            schedule.append(np.asarray(startWeights, dtype=np.float32))
    return schedule
