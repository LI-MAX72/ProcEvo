import networkx as nx
from pyvis.network import Network
import seaborn as sns
import yaml
from inference.base.graph import Graph
from agent.register.register import agent_global_registry
import logging
import threading
import copy

main_logger = logging.getLogger('global') 

class AgentGraph(Graph):
    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        
        self._nodes_num = agent_global_registry.agent_num
        self._edges_num = 0
        for agent in agent_global_registry.unique_agents.values():
            self._add_node(agent)
        print("-"*10+"\033[31mAgent Graph Initialized\033[0m"+"-"*10)

    @property
    def hash_nodes(self):
        with self._lock:
            return [node.hash for node in self._nodes]
    
    @property
    def role_nodes(self):
        with self._lock:
            return [node.role for node in self._nodes]
    
    def get_agent_from_index(self, index):
        with self._lock:
            if 0 <= index < len(self._nodes):
                return self._nodes[index]
            return None
    
    def get_agent_from_role(self, role):
        with self._lock:
            for agent in self._nodes:
                if agent.role == role:
                    return agent
            return None
    
    def get_agent_from_hash(self, hash):
        with self._lock:
            for agent in self._nodes:
                if agent.hash == hash:
                    return agent
            return None
    
    def get_agent_dialog_history(self, agent_role_list: list, **kwargs):
        """get agent dialog history"""
        question = kwargs.get("question", None)
        history = []
        
        with self._lock:
            # Keep a reference to the read-only agent template.
            targets = [self.get_agent_from_role(role) for role in agent_role_list]
        
        for agent in targets:
            if agent:
                for h in getattr(agent, "simplified_dialog_history", []):
                    history.append(h)
                    
        if len(agent_role_list) == 0 and question is not None:
            history = [{'role': 'system', 'content': 'You are an assistant. Your task is to {}'.format(question)}]
        
        if len(history) == 0:
            main_logger.warning("Dialog history is empty via get_agent_dialog_history")
            
        return history    
    
    @property
    def agent_prompt(self):
        with self._lock:
            agent_prompt = []
            for agent in self._nodes:
                if agent.role != "TerminatorAgent":
                    agent_prompt.append(f"Agent {agent.role} using model {agent.model}' hash: {agent.hash}")
            return "\n".join(agent_prompt)
    
    @property
    def terminator_agent_index(self):
        with self._lock:
            for agent in self._nodes:
                if agent.role == "TerminatorAgent":
                    return agent.index
            return None
    
    @property
    def search_agent_indices(self):
        with self._lock:
            indices = []
            for agent in self._nodes:
                if agent.role in ["WebsiteAgent", "BingAgent", "ArxivAgent"]:
                    indices.append(agent.index)
            return indices
    
    def agent_list(self):
        with self._lock:
            agent_info_list = [
                f"index:{agent.index}, role:{agent.role}, model:{agent.model}, hash:{agent.hash}, tool:{agent.tools}"
                for agent in self._nodes
            ]
            return '\n'.join(agent_info_list)
    
    def add_edge_safe(self, u, v, index):
        with self._lock:
            self._add_edge(u, v, index)

    def visualize(self, path="agent_graph.html"):
        # Snapshot the graph to minimize time under the lock.
        with self._lock:
            current_nodes = list(self._nodes)
            current_edges = list(self._edges)
            current_hashes = [node.hash for node in current_nodes]
        
        # Compute colors and render outside the lock.
        try:
            def generate_color_map(node_ids):
                # Build a stable palette without changing global plotting state.
                color_palette = sns.color_palette("husl", len(node_ids)).as_hex()
                color_map = {node_id: color_palette[i % len(color_palette)] for i, node_id in enumerate(node_ids)}
                return color_map

            node_color_map = generate_color_map(current_hashes)
            edge_color_map = generate_color_map([edge.index for edge in current_edges])
            
            G = nx.MultiDiGraph()
            edge_labels = {}
            for node in current_nodes:
                G.add_node(node.index, label=f"{node.role}\nbase model: {node.model}\nindex: {node.index}", color=node_color_map[node.hash])
            
            for edge in current_edges:
                G.add_edge(edge.v.index, edge.u.index, color=edge_color_map[edge.index])
                edge_labels[(edge.v.index, edge.u.index)] = f"Reasoning..."
            
            net = Network(notebook=True, height="750px", width="100%", bgcolor="#FFFFFF", font_color="black", directed=True)
            net.from_nx(G)
            net.show(path)
            
        except Exception as e:
            main_logger.error(f"Visualization failed: {e}")

    @property
    def num(self):
        return self._nodes_num
    
    def add_agent(self):
        with self._lock: pass
    def delete_agent(self):
        with self._lock: pass
