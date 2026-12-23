from agent.register.register import agent_global_registry
from inference.reasoning.reasoning import GraphReasoning
from inference.graph.agent_graph import AgentGraph

class BenchmarkRunner:
    def __init__(
        self,
        personas_path,
        global_config,
        policy_config_path=None,
        visualize=True,
    ):
        self.personas_path = personas_path
        self.global_config = global_config
        self.policy_config_path = policy_config_path
        self.visualize = visualize
        self.max_step_num = self.global_config.get('graph').get('max_step_num')
        self.save_state = False
        # Register once. Re-registering for every task leaves old hashed agent
        # instances in the global registry and silently expands the policy graph.
        agent_global_registry.register_all_agents(self.personas_path)

    def setup_reasoning(self, data_item):
        agent_global_registry.reset_all_agents()
        graph = AgentGraph()
        return GraphReasoning(
            data_item,
            graph,
            policy_config_path=self.policy_config_path,
        ), graph

    def run_reasoning(self, data_item):
        reasoning, _ = self.setup_reasoning(data_item)
        reasoning.start(self.save_state if self.save_state else None)
        self.save_state = False
        
        final_ans, _ = reasoning.n_step(self.max_step_num)

        if self.visualize:
            reasoning.visualize_path()
            reasoning.visualize_graph()

        return final_ans
