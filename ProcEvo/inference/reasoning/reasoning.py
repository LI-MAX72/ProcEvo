from typing import List
import json
import yaml
import os
import copy
import logging
from concurrent.futures import ThreadPoolExecutor, wait, ALL_COMPLETED

from inference.reasoning.path import ReasoningState, GraphReasoningPath
from inference.graph.agent_graph import AgentGraph
from inference.graph.action_graph import ActionGraph
from inference.policy.procevo_policy import ProcEvoPolicy

from utils.logging import LogManager

from agent.register.register import agent_global_registry
from agent.agent_info.global_info import GlobalInfo

from tasks.evaluator import BenchmarkEvaluator

global_config = yaml.safe_load(open("./config/global.yaml", "r"))
main_logger = logging.getLogger('global') 

class GraphReasoning:
    def __init__(
        self,
        task: json,
        graph: AgentGraph,
        env=None,
        env_name=None,
        policy_config_path=None,
    ):
        self.task = task
        self.agent_graph = graph
        self.action_graph = ActionGraph()
        self.reasoning_paths: List[GraphReasoningPath] = []
        
        self.max_parallel_paths = global_config.get("graph").get("max_parallel_paths")
        
        self.final_answer = ""
        self.answers = []

        self.global_logger = LogManager("./config/global.yaml", self.task.get("type"))

        self.workspace_path = self.global_logger.folder_path
        policy_kwargs = {}
        if policy_config_path:
            policy_kwargs["config_path"] = policy_config_path
        self.policy = ProcEvoPolicy(
            agent_graph=self.agent_graph,
            action_graph=self.action_graph,
            **policy_kwargs,
        )

        self.env = env
        self.env_name = env_name
        main_logger.info("{}[Graph Reasoning Initialized]{}".format("-"*30, "-"*30))
        main_logger.info(global_config)
    
    def save_checkpoint(self, save_data):
        main_logger.info("{}[Save Checkpoint]{}".format("-"*30, "-"*30))
        cur_acc = save_data["best_acc"]
        cur_data_len =  save_data["best_data_len"]
        tag = "acc_{}-data_{}".format(cur_acc, cur_data_len)
        self.policy.save_model(path=None, tag=tag)

    def start(self, save_data):
        if save_data != None:
            self.save_checkpoint(save_data)
        print("-"*10+"\033[1;31mGraph Reasoning Start\033[0m"+"-"*10)
        main_logger.info("{}[Graph Reasoning Start]{}".format("-"*30, "-"*30))
        main_logger.info("Task:\n{}".format(self.task.get("Question")))
        
        # Initialize the policy for this task.
        global_info = GlobalInfo(path_id="-1", 
                                    workpath=self.workspace_path, 
                                    task=self.task, 
                                    env=self.env, 
                                    env_name=self.env_name)
        matches = self.policy.forward(global_info)
        
        for index, match in enumerate(matches):
            runtime_path_id = self.policy.get_initial_runtime_path_id(
                self.task,
                index,
                default=str(index),
            )
            lineage_path_id = str(index)
            path_workspace = os.path.join(self.workspace_path, f"path_{runtime_path_id}")
            os.makedirs(path_workspace, exist_ok=True)

            global_info = GlobalInfo(path_id=runtime_path_id,
                                    workpath=path_workspace, 
                                    task=self.task, 
                                    env=self.env, 
                                    env_name=self.env_name)
            global_info.runtime_path_id = runtime_path_id
            global_info.original_path_id = lineage_path_id
            global_info.lineage_path_id = lineage_path_id
            global_info.workflow.runtime_path_id = runtime_path_id
            global_info.workflow.original_path_id = lineage_path_id
            global_info.workflow.lineage_path_id = lineage_path_id
            
            original_agent = agent_global_registry.get_agent_from_idx(match)
            agent = copy.deepcopy(original_agent)
            agent.activate(global_info)
            
            main_logger.info("[Path {} Initialized]".format(runtime_path_id))
            print("\033[1;36mPath {} Initialized\033[0m".format(runtime_path_id))
  
            reasoning_path = GraphReasoningPath(start_agent=agent, 
                                                max_parallel_paths=self.max_parallel_paths, 
                                                action_graph=self.action_graph,
                                                agent_sequence=[],
                                                index=runtime_path_id,
                                                global_info = copy.deepcopy(global_info),
                                                global_logger = self.global_logger,
                                                workspace_path=path_workspace,
                                                state=copy.deepcopy(ReasoningState.INITIALIZED),
                                                env=self.env,
                                                env_name=self.env_name,
                                                policy=self.policy
                                                )
            
            self.reasoning_paths.append(reasoning_path)
            main_logger.info("Reasoning Path: {}\nAgent Sequence: {}\n".format(index, reasoning_path.print_agent_sequence()))
    
    def n_step(self, n:int):
        for i in range(n):
            self.step()
            if self.check_finalize():
                break
        return self.finalize()
    
    def step(self):
        main_logger.info("{}[STEP]{}".format("-"*30, "-"*30))

        def run_single_path_step(reasoning_path):
            if reasoning_path.state not in [ReasoningState.FINALIZING, ReasoningState.DISCARDING, ReasoningState.SPLITING]:
                try:
                    # The policy synchronizes concurrent forward calls.
                    reasoning_path.step()
                except Exception as e:
                    main_logger.error(f"CRITICAL ERROR in Path {reasoning_path.index}: {e}", exc_info=True)
                    reasoning_path.state = ReasoningState.DISCARDING
            return reasoning_path

        active_paths = self.reasoning_paths[:self.max_parallel_paths]
        
        with ThreadPoolExecutor(max_workers=len(active_paths)) as executor:
            futures = []
            for path in active_paths:
                futures.append(executor.submit(run_single_path_step, path))
            
            # Wait for all workers, including those blocked by a policy update.
            wait(futures, return_when=ALL_COMPLETED)

        # Handle branching and termination sequentially.
        buffer_reasoning_paths = []
        for reasoning_path in self.reasoning_paths[:self.max_parallel_paths]: 
            if reasoning_path.state == ReasoningState.SPLITING :
                current_path_count = len(self.reasoning_paths) + len(buffer_reasoning_paths)
                print("\033[1;36mPath {} Split\033[0m".format(reasoning_path.index))
                
                split_reasoning_paths = reasoning_path.split(current_path_count)
                
                if len(split_reasoning_paths) > 0:
                    main_logger.info("Split Reasoning Paths: {} From Path {}".format([path.index for path in split_reasoning_paths], reasoning_path.index))
                buffer_reasoning_paths.extend(split_reasoning_paths)
            
            elif reasoning_path.state == ReasoningState.FINALIZING:
                print("\033[1;36mPath {} Finalize\033[0m".format(reasoning_path.index))
                main_logger.info("{}[Reasoning Path{} FINALIZING]{}".format("-"*30, reasoning_path.index, "-"*30))

        self.reasoning_paths.extend(buffer_reasoning_paths)
        self.print_paths()
        self.update_graph()
        
        return self.answers
    
    def aggregate_answers(self, global_info, answers:list, query_func=None) -> str:
        if query_func is None:
            if len(answers) == 0:
                return None
            else:
                return answers[-1] 
        # Return the output path directly for code tasks.
        if self.task.get("type") in ["SRDD", "CW", "HE"]:
            return global_info.code_path
        
        prompt_filepath = "prompts/general/answer_prompt.json" 
        with open(prompt_filepath, "r") as f:
            prompt = json.load(f)
        
        if self.task.get("type") in ["MMLU", "MMLU-Pro", "HLE"]:
            answer_prompt =  "\n".join(prompt["MMLU_aggregation"]).format(str(["{}\n".format(answer) for answer in answers]))
        elif self.task.get("type") == "GAIA":
            answer_prompt =  "\n".join(prompt["GAIA_aggregation"]).format(str(["{}\n".format(answer) for answer in answers]))
        elif self.task.get("type") in ["GSM-Hard", "gsm-hard", "GSM8K"]:
            answer_prompt = "\n".join(prompt["gsm_aggregation"]).format(str(["{}\n".format(answer) for answer in answers]))
        else: 
            answer_prompt = "\n".join(prompt["answer_aggregation"]).format(str(["{}\n".format(answer) for answer in answers]))
        
        raw_response, _ = query_func(messages=answer_prompt)
        if raw_response and len(raw_response) != 0:
            return raw_response
        elif len(answers) != 0:
            return answers[-1]
        else:
            return "FAILED_TO_AGGREGATE"

    def majority_vote(self, answers: List) -> str:
        if not answers: return ""
        if self.task.get("type") in ["MMLU", "MMLU-Pro", "HLE"]:
            answers = [BenchmarkEvaluator.extract_choice_answer(answer) for answer in answers]
        elif self.task.get("type") in ["gsm-hard", "GSM8K"]:
            answers = [BenchmarkEvaluator.extract_math_answer(answer) for answer in answers]
        
        answer_counts = {}
        for answer in answers:
            answer = str(answer).strip()
            answer_counts[answer] = answer_counts.get(answer, 0) + 1
        
        if not answer_counts: return ""
        max_count = max(answer_counts.values())
        most_common = [ans for ans, count in answer_counts.items() if count == max_count]
        return most_common[-1]

    def finalize(self):
        print("-"*10+"\033[1;31mGraph Reasoning Finalize\033[0m"+"-"*10)
        
        for idx, reasoning_path in enumerate(self.reasoning_paths):
            if hasattr(reasoning_path, "last_query_func"):
                aggregated_answer = self.aggregate_answers(reasoning_path.global_info, reasoning_path.global_info.state_answers, reasoning_path.last_query_func)
            else:
                aggregated_answer = self.aggregate_answers(reasoning_path.global_info, reasoning_path.global_info.state_answers)
            
            main_logger.info("[Path {} Aggregated Answer]: {}".format(idx, aggregated_answer))
            runtime_path_id = getattr(
                reasoning_path.global_info,
                "runtime_path_id",
                reasoning_path.index,
            )
            
            transition = None
            if self.task.get("type") in ["MMLU-Pro", "HLE"]:
                transition = {
                    'state': reasoning_path.global_info.workflow.state,
                    'reward': 1 if BenchmarkEvaluator.check_choice(aggregated_answer, self.task.get("Answer")) else -1,
                    'action': None, 'next_state': None, 'done': True, 'path_id': runtime_path_id
                }
            elif self.task.get("type") == "GSM-Hard":
                transition = {
                    'state': reasoning_path.global_info.workflow.state,
                    'reward': 1 if BenchmarkEvaluator.check_gsm8k(aggregated_answer, self.task.get("Answer")) else -1,
                    'action': None, 'next_state': None, 'done': True, 'path_id': runtime_path_id
                }
            elif self.task.get("type") in ["SRDD", "HE"]:
                reward, metrics = BenchmarkEvaluator.check_srdd(aggregated_answer, reasoning_path.global_info.task.get("Question"))
                transition = {
                    'state': reasoning_path.global_info.workflow.state,
                    'reward': reward,
                    'action': None, 'next_state': None, 'done': True, 'path_id': runtime_path_id, 'metrics': metrics
                }
            elif self.task.get("type") == "CW":
                reward, metrics = BenchmarkEvaluator.check_commongen(concepts=reasoning_path.global_info.task.get("concepts"), text_path=aggregated_answer)
                transition = {
                    'state': reasoning_path.global_info.workflow.state,
                    'reward': reward,
                    'action': None, 'next_state': None, 'done': True, 'path_id': runtime_path_id, 'metrics': metrics
                }

            if transition :
                self.policy.finalize_task(transition, reasoning_path.global_info)

            if aggregated_answer is not None:
                self.answers.append(aggregated_answer)
        self.policy.collect_and_package_task(self.task)
        update_info = self.policy.update()
        if update_info:
            print(f"🔥 Model Updated! Loss: {update_info.get('policy_loss', 0):.4e}")

        for agent in agent_global_registry.agents.values():
            agent.reset()
        
        if self.task.get("type") in ["SRDD", "CW", "HE"]:
            valid_answers = [ans for ans in self.answers if ans and isinstance(ans, str) and os.path.exists(ans)]
            if not valid_answers:
                self.final_answer = ""
                main_logger.error("[Finalize] No valid code files found.")
            else:
                self.final_answer = valid_answers[-1]
        else:
            if len(self.answers) == 1:
                self.final_answer = self.answers[0]
            elif len(self.answers) > 1:
                self.final_answer = self.majority_vote(self.answers)
            else:
                self.final_answer = ""

        main_logger.info("[Final Answer]: {}".format(self.final_answer))   
        print("-"*10+"\033[1;31mGraph Reasoning Finalized\033[0m"+"-"*10)
        
        return self.final_answer, self.task.get("Answer")

    def visualize_path(self):
        for reasoning_path in self.reasoning_paths:
            reasoning_path.global_info.workflow.visualize()
    
    def visualize_graph(self):
        os.makedirs(self.workspace_path, exist_ok=True)
        self.agent_graph.visualize(os.path.join(self.workspace_path, "agent_graph.html"))
        self.action_graph.visualize(os.path.join(self.workspace_path, "action_graph.html"))

    def print_paths(self):
        for reasoning_path in self.reasoning_paths:
            main_logger.info("Reasoning Path: {}\nAgent Sequence: {}\n".format(reasoning_path.index, reasoning_path.print_agent_sequence()))
    
    def format_index(self):
        for index, reasoning_path in enumerate(self.reasoning_paths):
            reasoning_path.index = index
    
    def update_graph(self):
        for index, reasoning_path in enumerate(self.reasoning_paths):
            for successor, predecessor in zip(reasoning_path.agent_sequence[:-1], reasoning_path.agent_sequence[1:]):
                successor_agent = agent_global_registry.get_agent_from_idx(successor.get("hash"))
                predecessor_agent = agent_global_registry.get_agent_from_idx(predecessor.get("hash"))
                res = self.agent_graph._get_edge(predecessor_agent, successor_agent)
                if res is None or index not in res:
                    if hasattr(self.agent_graph, "add_edge_safe"):
                        self.agent_graph.add_edge_safe(predecessor_agent, successor_agent, index)
                    else:
                         self.agent_graph._add_edge(predecessor_agent, successor_agent, index)
    
    def check_finalize(self):
        for reasoning_path in self.reasoning_paths[:self.max_parallel_paths]:
            if reasoning_path.state != ReasoningState.FINALIZING and reasoning_path.state != ReasoningState.DISCARDING:
                return False
        return True
