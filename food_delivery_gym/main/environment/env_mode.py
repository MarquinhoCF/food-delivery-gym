from enum import Enum, auto

class EnvMode(Enum):
    TESTING = auto()
    TRAINING = auto()
    EVALUATING = auto()
    # Clone de busca do rollout e do MCTS. Não é o episódio real.
    HYPOTHETICAL = auto()

    def collects_episode_statistics(self) -> bool:
        return self is EnvMode.TESTING or self is EnvMode.EVALUATING

    def __lt__(self, other):
        return self.value < other.value

    def __gt__(self, other):
        return self.value > other.value

    def __le__(self, other):
        return self.value <= other.value

    def __ge__(self, other):
        return self.value >= other.value
