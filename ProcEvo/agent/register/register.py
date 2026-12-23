from typing import Any, Optional
import threading
import copy
from agent.reasoning_agent import Reasoning_Agent
from utils.file_utils import iter_jsonl

class AgentRegister:
    def __init__(self):
        self.agents = {}
        self.unique_agents = {}
        self._lock = threading.Lock()

    def _register_agent(self, name, agent):
        with self._lock:
            if agent.hash in self.unique_agents:
                return 
            self.agents[name] = agent
            self.unique_agents[agent.hash] = agent
    
    def __call__(self, *args: Any, **kwds: Any):
        def decorator(cls):
            agent = cls(*args, **kwds)
            self._register_agent(agent.role, agent)
            return cls
        return decorator

    @property 
    def agent_config(self):
        return getattr(self, '_agent_personas', [])
    
    @property
    def agent_num(self):
        with self._lock:
            return len(self.unique_agents)
    
    @property
    def agent_names(self):
        with self._lock:
            return list(self.agents.keys())
    
    @property
    def agent_identifiers(self):
        with self._lock:
            return list(self.unique_agents.keys())
    
    def get_agent_from_name(self, name):
        with self._lock:
            return self.agents.get(name)
    
    def get_agent_from_idx(self, idx):
        with self._lock:
            return self.unique_agents.get(idx) 
            
    def get_agent_instance(self, idx_or_name) -> Optional[Any]:
        """
        Return a deep copy of the agent under the registry lock.
        Each worker should use its own copy.
        """
        with self._lock:
            agent = self.unique_agents.get(idx_or_name) or self.agents.get(idx_or_name)
            if agent:
                return copy.deepcopy(agent)
            return None

    def create_agent(self, name):
        with self._lock:
            base_agent = self.agents.get(name)
            if not base_agent:
                raise ValueError(f"Agent {name} not registered")
            
            agent = base_agent.reinitialize()
            
            if agent.hash in self.unique_agents:
                raise ValueError(f"Agent {name} with hash {agent.hash} already registered")
            
            self.unique_agents[agent.hash] = agent
            return agent

    def register_all_agents(self, personas_path):
        with self._lock:
            self.agents.clear()
            self.unique_agents.clear()
            self._agent_personas = list(iter_jsonl(personas_path))
            self._total_agent_num = len(self._agent_personas)
        
        for index in range(self._total_agent_num):
            self._initialize_agent(index)
    
    def reset_all_agents(self):
        with self._lock:
            for agent in self.unique_agents.values():
                agent.reset()
            
    def _initialize_agent(self, index):
        persona = self._agent_personas[index]
        
        agent_role_name = persona.get("name")
        agent_role_prompt = persona.get("role_prompt")
        agent_model_type = persona.get("model_type", None)
        agent_actions = persona.get("actions", None)
        agent_policy = persona.get("policy", None)
        
        if persona.get("agent_type") == "reasoning":
            agent = Reasoning_Agent(role=agent_role_name, 
                                  role_prompt=agent_role_prompt, 
                                  index=index,
                                  model=agent_model_type,
                                  actions=agent_actions,
                                  policy=agent_policy)
            self._register_agent(agent_role_name, agent)

    def __getattribute__(self, name: str) -> Any:
        return super().__getattribute__(name)

agent_global_registry = AgentRegister()
