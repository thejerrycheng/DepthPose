import random
import numpy as np

class RobotGatedHeuristic:
    def __init__(self):
        self.expert_acts = False

    def reset(self):
        self.expert_acts = False

    def evaluate_state(self):
        if self.expert_acts and not self._is_uncertain():
            self.expert_acts = False
            # print("switch to:", self.expert_acts)
        elif not self.expert_acts and self._is_uncertain():
            self.expert_acts = True
            # print("switch to:", self.expert_acts)
        # else:
            # print("stay")
        # print()

    def _is_uncertain(self):
        raise NotImplementedError("_is_uncertain has not been defined for this heuristic type")


class RandomRobotGatedHeuristic(RobotGatedHeuristic):
    def __init__(self, config, intervention_seed):
        super().__init__()
        self.prob_from_robot_to_expert = config.prob_from_robot_to_expert
        self.prob_from_expert_to_robot = config.prob_from_expert_to_robot

        self.rng = np.random.default_rng(intervention_seed)
        print("INTERVENTION SEED IS ", intervention_seed)

    def _is_uncertain(self):
        if self.expert_acts:
            # if random < prob to switch to robot,
            # we want to switch to the robot,
            # we are certain (not uncertain)
            value = self.rng.random()
            # print(self.expert_acts, value, self.prob_from_expert_to_robot)
            return not (value < self.prob_from_expert_to_robot)
        else:
            # if random < prob to switch to expert,
            # we want to switch to the expert,
            # we are uncertain
            value = self.rng.random()
            # print(self.expert_acts, value, self.prob_from_robot_to_expert)
            return value < self.prob_from_robot_to_expert

# This class is created to collect data for analysis
# We have human-gated intervention but with a condition:
# If a human intervention has started, it has to continue 
# till the end of the episode
class HumanGatedHeuristicFinishAfterStart(RobotGatedHeuristic):
    def _is_uncertain(self):
        return self.expert_acts

    def evaluate_state(self):
        pass

    def start_human_intervention(self):
        # print("START HUMAN CONTROL")
        self.expert_acts = True