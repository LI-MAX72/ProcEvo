from enum import Enum
import yaml
import uuid
from agent.register.register import agent_global_registry
from inference.graph.action_graph import ActionGraph
import os
import copy
from agent.agent_info.global_info import GlobalInfo

global_config = yaml.safe_load(open("./config/global.yaml", "r"))

class ReasoningState(Enum):
    INITIALIZED = 1
    SPLITING = 2
    ANSWERING = 3
    FINALIZING = 4
    DISCARDING = 5
    AGGREGATING = 6

class GraphReasoningPath:
    def __init__(self, start_agent, max_parallel_paths, global_logger, workspace_path, action_graph:ActionGraph, frontier=[], agent_sequence = [],  index = None, global_info:GlobalInfo=None, state = ReasoningState.INITIALIZED, env=None, env_name=None, policy=None):
        
        self.state = state
        self.index = str(index) if index is not None else index
        self.global_logger = global_logger
        self.workspace_path = workspace_path
        self.action_graph = action_graph
        self.frontier = frontier
        
        global_logger.create_logger('path{}_logger'.format(index), os.path.join(workspace_path, "path{}.log".format(index)), "INFO")
        self.logger = global_logger.get_logger('path{}_logger'.format(index))
        self.workflow_path = os.path.join(workspace_path, "path_{}.jsonl".format(index))
        self.workcode_path = os.path.join(workspace_path, "code_{}.py".format(index))

        self.start_agent = start_agent
        self.agent_sequence = agent_sequence
        if self.agent_sequence == []:
            self.agent_sequence.append(start_agent.unique_identifier)
        
        self.max_parallel_paths = max_parallel_paths
        self.max_step_num = global_config.get("graph").get("max_step_num")
        
        self.current_agent = start_agent
        self.next_agents = []
        
        self.env = env
        self.env_name = env_name

        self.policy = policy

        self.global_info = global_info
        self.global_info.logger = self.logger
        self.global_info.workpath = self.workspace_path
        self.global_info.path_id = self.index
        self.global_info.runtime_path_id = self.index
        if not hasattr(self.global_info, "original_path_id"):
            self.global_info.original_path_id = self.index
        if not hasattr(self.global_info, "lineage_path_id"):
            self.global_info.lineage_path_id = self.global_info.original_path_id
        self.global_info.workflow.path_id = self.index
        self.global_info.workflow.runtime_path_id = self.index
        self.global_info.workflow.original_path_id = self.global_info.original_path_id
        self.global_info.workflow.lineage_path_id = self.global_info.lineage_path_id
    
        self.logger.info("{}[Reasoning Path{} Start]{}".format("-"*30,self.index, "-"*30))
        self.logger.info("Reasoning Path{}:{}".format(self.index, state))
        self.logger.info("Start agent: {}".format(start_agent.role))
        self.logger.info("Previous Agent sequence: {}".format(self.print_agent_sequence()))

    def update_global_info(self, current_action):
        self.global_info.update(current_action)
        self.logger.info("Updated global_info: {}".format(self.global_info.__dict__))

    def step(self):
        override = os.environ.get("PROCEVO_EXTERNAL_TOOLS_ENABLED")
        external_tools_enabled = (
            override.strip().lower() not in {"0", "false", "no", "off"}
            if override is not None
            else global_config.get("external_tools_enabled")
        )
        
        current_action, terminated = self.current_agent.take_action(self.global_info, external_tools_enabled, self.env, self.env_name)
        
        self.current_agent.deactivate()
        self.update_global_info(current_action)
        
        node_id = str(uuid.uuid4())
        self.action_graph.add_action(node_id, current_action.to_dict(), self.current_agent.role) 
        for successor in self.frontier:
            self.action_graph.add_dependency(successor, node_id)
        self.frontier = [node_id]

        if self.policy is not None and hasattr(self.policy, "submit_agent_call_judge_action_complete"):
            try:
                self.policy.submit_agent_call_judge_action_complete(
                    self.global_info,
                    current_action,
                )
            except Exception as exc:
                self.logger.warning(f"Action-complete judge hook failed: {exc}")

        if terminated or len(self.agent_sequence) >= self.max_step_num:
            self.state = ReasoningState.FINALIZING
            self.last_agent = self.current_agent
            self.last_query_func = self.current_agent.query_func
            return self.state
        
        # Next agent selection
        next_agents_idx = self.policy.forward(self.global_info)
        
        self.next_agents = [copy.deepcopy(agent_global_registry.get_agent_from_idx(idx)) for idx in next_agents_idx]
        
        if len(self.next_agents) == 1:
            self.current_agent = self.next_agents[0]
            self.current_agent.activate(global_info=self.global_info, initial_dialog_history=self.current_agent.initial_dialog_history)
            self.agent_sequence.append(self.current_agent.unique_identifier)
            self.state = ReasoningState.ANSWERING
            return self.state
        else:
            for agent in self.next_agents:
                agent.activate(global_info=self.global_info, initial_dialog_history=agent.initial_dialog_history)
            self.state = ReasoningState.SPLITING
            return self.state
    def split(self, current_path_num):
        split_reasoning_paths = []
        # At capacity, continue with the first candidate on the current path.
        if current_path_num >= self.max_parallel_paths:
            self.current_agent = self.next_agents[0]
            self.agent_sequence.append(self.current_agent.unique_identifier)
            self.state = ReasoningState.ANSWERING
            if self.policy is not None and hasattr(self.policy, "discard_unconsumed_fork_runtime_path_ids"):
                self.policy.discard_unconsumed_fork_runtime_path_ids(
                    self.global_info,
                    getattr(self.global_info, "runtime_path_id", self.index),
                )
            return split_reasoning_paths
        
        # Keep the first candidate on the current path and split the remainder.
        # Number child paths starting at one.
        for i, agent in enumerate(self.next_agents[1:self.max_parallel_paths-current_path_num+1], start=1):
            agent_sequence = copy.deepcopy(self.agent_sequence)
            
            # Guard against failures when copying the environment.
            env = None
            if self.env is not None:
                try:
                    env = copy.deepcopy(self.env)
                except Exception as e:
                    self.logger.warning(f"Env deepcopy failed: {e}. Fallback to shallow copy.")
                    env = copy.copy(self.env) 

            parent_runtime_path_id = str(
                getattr(self.global_info, "runtime_path_id", None) or self.index
            )
            lineage_parent_path_id = str(
                getattr(self.global_info, "lineage_path_id", None)
                or getattr(self.global_info, "original_path_id", None)
                or parent_runtime_path_id
            )
            lineage_path_id = f"{lineage_parent_path_id}_{i}"
            path_index = lineage_path_id
            if self.policy is not None and hasattr(self.policy, "consume_fork_runtime_path_id"):
                path_index, consumed_lineage_path_id = self.policy.consume_fork_runtime_path_id(
                    self.global_info,
                    parent_runtime_path_id,
                    i,
                )
                lineage_path_id = consumed_lineage_path_id or lineage_path_id
            
            base_workspace = os.path.dirname(self.workspace_path.rstrip(os.sep))
            new_workspace_path = os.path.join(base_workspace, f"path_{path_index}")
            os.makedirs(new_workspace_path, exist_ok=True)
            
            # [Fix] Duplicating context for new child paths
            new_global_info = copy.deepcopy(self.global_info)
            new_global_info.path_id = path_index
            new_global_info.runtime_path_id = path_index
            new_global_info.original_path_id = lineage_path_id
            new_global_info.lineage_path_id = lineage_path_id
            new_global_info.parent_path_id = parent_runtime_path_id
            new_global_info.workpath = new_workspace_path
            new_global_info.workflow.workpath = new_workspace_path
            new_global_info.workflow.path_id = path_index
            new_global_info.workflow.runtime_path_id = path_index
            new_global_info.workflow.original_path_id = lineage_path_id
            new_global_info.workflow.lineage_path_id = lineage_path_id
            new_global_info.workflow.parent_path_id = parent_runtime_path_id
            
            # Duplicate the code file so multiple agents typing don't clobber each other
            if new_global_info.code_path and os.path.exists(new_global_info.code_path):
                import shutil
                new_code_file_name = os.path.basename(new_global_info.code_path)
                new_code_path = os.path.join(new_workspace_path, new_code_file_name)
                shutil.copy2(new_global_info.code_path, new_code_path)
                new_global_info.code_path = new_code_path

            agent.workspace_path = new_workspace_path
            
            reasoning_path = GraphReasoningPath(
                start_agent=agent, 
                max_parallel_paths=self.max_parallel_paths, 
                action_graph=self.action_graph, 
                agent_sequence=agent_sequence,
                index=path_index, # Use the runtime path ID assigned by the policy.
                global_info=new_global_info,
                state=ReasoningState.ANSWERING,
                global_logger=self.global_logger,
                workspace_path=new_workspace_path,
                env=env,
                frontier=self.frontier,
                policy=self.policy
            )
            
            reasoning_path.agent_sequence.append(agent.unique_identifier)
            reasoning_path.current_agent = agent
            reasoning_path.next_agents = []
            split_reasoning_paths.append(reasoning_path)
            print("\033[1;36mPath {} Initialized (split from path {})\033[0m".format(path_index, self.index))
        
        # Continue the current path with the first candidate.
        self.current_agent = self.next_agents[0]
        self.agent_sequence.append(self.current_agent.unique_identifier)
        self.state = ReasoningState.ANSWERING
        if self.policy is not None and hasattr(self.policy, "discard_unconsumed_fork_runtime_path_ids"):
            self.policy.discard_unconsumed_fork_runtime_path_ids(
                self.global_info,
                getattr(self.global_info, "runtime_path_id", self.index),
            )
        return split_reasoning_paths
    def print_agent_sequence(self):
        agent_sequence = "".join([agent.get("role") + "->" for agent in self.agent_sequence[:-1]] + [self.agent_sequence[-1].get("role")])
        return agent_sequence
