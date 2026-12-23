import yaml
import networkx as nx
from inference.base.graph import Graph
from pyvis.network import Network
from agent.agent_info.actions import REASONING_ACTION_LIST, TOOL_ACTION_LIST, TERMINATION_ACTION_LIST
import threading
import copy
import os

class ActionGraph(Graph):
    def __init__(self):
        super().__init__()
        self.REASONING_ACTION_LIST = REASONING_ACTION_LIST
        self.TOOL_ACTION_LIST = TOOL_ACTION_LIST
        self.TERMINATION_ACTION_LIST = TERMINATION_ACTION_LIST
        self._lock = threading.Lock()
        global_config = yaml.safe_load(open("./config/global.yaml", "r"))
        override = os.environ.get("PROCEVO_EXTERNAL_TOOLS_ENABLED")
        external_tools_enabled = (
            override.strip().lower() not in {"0", "false", "no", "off"}
            if override is not None
            else global_config.get("external_tools_enabled")
        )
        if external_tools_enabled:
            self.actions_collection = REASONING_ACTION_LIST + TOOL_ACTION_LIST + TERMINATION_ACTION_LIST
        else:
            self.actions_collection = REASONING_ACTION_LIST + TERMINATION_ACTION_LIST

    def add_action(self, action_id, action_data, agent_data):
        # Store a deep copy to isolate concurrent updates.
        safe_action_data = copy.deepcopy(action_data)
        safe_agent_data = copy.deepcopy(agent_data)
        
        with self._lock:
            self._add_node({"id": action_id, "action": safe_action_data, "agent": safe_agent_data})

    def add_dependency(self, from_action_id, to_action_id):
        with self._lock:
            self._add_edge(from_action_id, to_action_id, len(self._edges))

    def visualize(self, path="action_graph.html"):
        # Hold the lock only while reading graph data.
        with self._lock:
            nodes_data = copy.deepcopy(self._nodes)
            edges_data = copy.deepcopy(self._edges)
        
        # Perform slow rendering and I/O outside the lock.
        try:
            G = nx.DiGraph()
            for node in nodes_data:
                label = ""
                status = "Unknown"
                if "action" in node and "action" in node["action"]:
                    label = str(node["action"]["action"].get("action", "")) + "\n" + str(node.get("agent", ""))
                    status = node["action"].get("success", "Unknown")
                
                color = "green" if status == "Success" else "red"
                G.add_node(node["id"], label=label, status=status, color=color)
            
            for edge in edges_data:
                G.add_edge(edge.u, edge.v)
            
            net = Network(notebook=True, height="750px", width="100%", bgcolor="#FFFFFF", font_color="black", directed=True)
            net.from_nx(G)
            net.show(path)
        except Exception as e:
            print(f"ActionGraph visualization error: {e}")

    def get_action_data(self, action_id):
        with self._lock: 
            for node in self._nodes:
                if node["id"] == action_id:
                    return copy.deepcopy(node) 
            return None
    
    def get_dependencies(self, action_id):
        with self._lock:
            return [edge.v for edge in self._edges if edge.u == action_id]
